//! Each room waits for one acknowledgement at a time. Only the dispatcher writes
//! a frontier envelope, and it keeps the ordinary stdio lock through the reply.

use super::{MAX_WORKER_LINE_BYTES, SharedStdioWorkerHandle, PhysicalQwenWorker};
use crate::error::{Result, RuntimeError, WorkerFatalError};
use crate::stdio_client::protocol::{
    FrontierBatchWidths, FrontierSlotReply, FrontierSlotRequest, WorkerErrorKind, WorkerRequest,
    WorkerResponse,
};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const LIVE_WINDOW: Duration = Duration::from_micros(500);
const HTTP_LOOPBACK_LIVE_WINDOW: Duration = Duration::from_micros(1_500);
const HTTP_REMOTE_LIVE_WINDOW: Duration = Duration::from_millis(15);
const CAPTURE_REPLY_BUDGET: usize = MAX_WORKER_LINE_BYTES - 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LiveGatherTransport {
    Stdio,
    LoopbackHttp,
    RemoteHttp,
}

impl LiveGatherTransport {
    pub(super) fn from_http_endpoint_url(endpoint_url: &str) -> Self {
        if crate::stdio_client::is_remote_worker_target(None, Some(endpoint_url)) {
            Self::RemoteHttp
        } else {
            Self::LoopbackHttp
        }
    }

    const fn gather_window(self) -> Duration {
        match self {
            Self::Stdio => LIVE_WINDOW,
            Self::LoopbackHttp => HTTP_LOOPBACK_LIVE_WINDOW,
            Self::RemoteHttp => HTTP_REMOTE_LIVE_WINDOW,
        }
    }
}

/// One physical worker's frontier scheduler and measured widths.
#[derive(Clone)]
pub struct FrontierStdioWorker {
    worker: Arc<BatchWorker>,
    live: mpsc::Sender<Command>,
}

struct BatchWorker {
    inner: PhysicalQwenWorker,
    limit: usize,
    hidden_size: usize,
    widths: Mutex<FrontierBatchWidths>,
}

impl FrontierStdioWorker {
    /// Start coalescing only if the measured worker advertises the frontier ABI.
    /// The worker-recommended cap is used unless the caller requests a cap.
    /// The initial job count does not constrain independent calibration cohorts.
    pub fn new(
        inner: impl Into<PhysicalQwenWorker>,
        active_jobs: usize,
        requested_max_batch_size: Option<usize>,
    ) -> Result<Option<Self>> {
        if active_jobs == 0 || requested_max_batch_size == Some(0) {
            return Err(RuntimeError::invalid_transition(
                "frontier batching requires positive jobs and batch size",
            ));
        }
        let inner = inner.into();
        let (recommended, hidden_size) = {
            let Some(recommended) = inner.frontier_max_batch_size() else {
                return Ok(None);
            };
            let hello = inner.provenance().measured_hello
                .expect("capability requires measured hello");
            (recommended, hello.hidden_size)
        };
        let worker = Arc::new(BatchWorker {
            inner,
            limit: requested_max_batch_size.unwrap_or(recommended),
            hidden_size,
            widths: Mutex::default(),
        });
        let (live, rx) = mpsc::channel();
        let dispatch = Arc::clone(&worker);
        let window = dispatch.inner.live_gather_transport().gather_window();
        std::thread::Builder::new()
            .name("portia-frontier-live".into())
            .spawn(move || run_live(dispatch.limit, window, &rx, |pending| dispatch.dispatch(pending)))?;
        Ok(Some(Self { worker, live }))
    }

    /// A live handle uses a bounded gather window and scopes expected-peer tracking to
    /// actively decoding spans, flushing immediately once all active spans arrive.
    /// Job identifiers must be unique across concurrent live and cohort handles.
    pub fn qwen_job(&self, job: usize) -> SharedStdioWorkerHandle {
        self.handle(job, PermitMode::live(), &self.live)
    }

    /// Deterministic calibration rounds wait for one eligible request or completion
    /// from each participant. Run all returned handles concurrently and drop each
    /// handle when its independent task returns, including on failure. Do not
    /// overlap cohorts or live handles with the same job IDs.
    pub fn qwen_cohort(&self, jobs: &[usize]) -> Result<Vec<SharedStdioWorkerHandle>> {
        let active: BTreeSet<_> = jobs.iter().copied().collect();
        if active.len() != jobs.len() {
            return Err(RuntimeError::invalid_transition(
                "duplicate job in deterministic frontier cohort",
            ));
        }
        let (tx, rx) = mpsc::channel();
        let dispatch = Arc::clone(&self.worker);
        std::thread::Builder::new()
            .name("portia-frontier-cohort".into())
            .spawn(move || run_cohort(&dispatch, &rx, active))?;
        Ok(jobs
            .iter()
            .map(|&job| self.handle(job, PermitMode::Cohort, &tx))
            .collect())
    }

    fn handle(
        &self,
        job: usize,
        mode: PermitMode,
        tx: &mpsc::Sender<Command>,
    ) -> SharedStdioWorkerHandle {
        let mut handle = SharedStdioWorkerHandle::qwen_job(self.worker.inner.clone(), job);
        handle.frontier = Some(FrontierPermit {
            job,
            limit: self.worker.limit,
            mode,
            tx: tx.clone(),
        });
        handle
    }

    #[must_use]
    pub fn effective_max_batch_size(&self) -> usize {
        self.worker.limit
    }

    #[must_use]
    pub fn actual_max_batch_size(&self) -> usize {
        let widths = self.actual_max_batch_size_by_operation();
        widths.prefill.max(widths.raw).max(widths.constrained)
    }

    #[must_use]
    pub fn actual_max_batch_size_by_operation(&self) -> FrontierBatchWidths {
        *self
            .worker
            .widths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

enum PermitMode {
    Cohort,
    Live {
        active_depth: AtomicUsize,
        parked_depth: AtomicUsize,
    },
}

impl PermitMode {
    const fn live() -> Self {
        Self::Live {
            active_depth: AtomicUsize::new(0),
            parked_depth: AtomicUsize::new(0),
        }
    }
}

pub(super) struct FrontierPermit {
    job: usize,
    pub(super) limit: usize,
    mode: PermitMode,
    tx: mpsc::Sender<Command>,
}

pub(super) struct ParkedFrontierGuard<'a>(&'a FrontierPermit);

impl Drop for ParkedFrontierGuard<'_> {
    fn drop(&mut self) {
        match &self.0.mode {
            PermitMode::Cohort => {}
            PermitMode::Live {
                active_depth,
                parked_depth,
            } => {
                let prev = parked_depth.fetch_sub(1, Ordering::AcqRel);
                if prev == 1 && active_depth.load(Ordering::Acquire) > 0 {
                    let _ = self.0.tx.send(Command::Active(self.0.job));
                }
            }
        }
    }
}

impl FrontierPermit {
    pub(super) fn set_active(&self, active: bool) {
        match &self.mode {
            PermitMode::Cohort => {}
            PermitMode::Live {
                active_depth,
                parked_depth,
            } => {
                if active {
                    let prev = active_depth.fetch_add(1, Ordering::AcqRel);
                    if prev == 0 && parked_depth.load(Ordering::Acquire) == 0 {
                        let _ = self.tx.send(Command::Active(self.job));
                    }
                } else {
                    let prev = active_depth
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |d| {
                            Some(d.saturating_sub(1))
                        })
                        .unwrap_or(0);
                    if prev == 1 && parked_depth.load(Ordering::Acquire) == 0 {
                        let _ = self.tx.send(Command::Parked(self.job));
                    }
                }
            }
        }
    }

    pub(super) fn park(&self) -> ParkedFrontierGuard<'_> {
        match &self.mode {
            PermitMode::Cohort => {}
            PermitMode::Live {
                active_depth,
                parked_depth,
            } => {
                let prev = parked_depth.fetch_add(1, Ordering::AcqRel);
                if prev == 0 && active_depth.load(Ordering::Acquire) > 0 {
                    let _ = self.tx.send(Command::Parked(self.job));
                }
            }
        }
        ParkedFrontierGuard(self)
    }

    pub(super) fn submit(&self, kv_slot: String, request: WorkerRequest) -> Result<WorkerResponse> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(Command::Request(Box::new(Submission {
                job: self.job,
                submitted: Instant::now(),
                lane: FrontierSlotRequest { kv_slot, request },
                reply,
            })))
            .map_err(|_| dispatcher_disconnected())?;
        rx.recv().map_err(|_| dispatcher_disconnected())?
    }
}

impl Drop for FrontierPermit {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Finished(self.job));
    }
}

fn dispatcher_disconnected() -> RuntimeError {
    WorkerFatalError::WorkerPoisoned {
        message: "frontier worker dispatcher disconnected".into(),
    }
    .into()
}

enum Command {
    Active(usize),
    Parked(usize),
    Finished(usize),
    Request(Box<Submission>),
}

struct Submission {
    job: usize,
    submitted: Instant,
    lane: FrontierSlotRequest,
    reply: mpsc::Sender<Result<WorkerResponse>>,
}

fn receive(
    command: Command,
    active: &mut BTreeSet<usize>,
    pending: &mut Vec<Submission>,
    pending_jobs: &mut BTreeSet<usize>,
) {
    match command {
        Command::Active(job) => {
            active.insert(job);
        }
        Command::Parked(job) | Command::Finished(job) => {
            active.remove(&job);
        }
        Command::Request(request) => {
            pending_jobs.insert(request.job);
            pending.push(*request);
        }
    }
}

fn run_live(
    limit: usize,
    window: Duration,
    rx: &mpsc::Receiver<Command>,
    mut dispatch: impl FnMut(Vec<Submission>),
) {
    let mut active = BTreeSet::new();
    while let Ok(first) = rx.recv() {
        let mut pending = Vec::new();
        let mut pending_jobs = BTreeSet::new();
        receive(first, &mut active, &mut pending, &mut pending_jobs);
        let Some(first) = pending.first() else {
            continue;
        };
        let deadline = first.submitted.max(Instant::now()) + window;
        while pending.len() < limit {
            // Drain already-queued commands first. Sleep inside the gather window only
            // while at least one actively decoding span has not yet submitted its step.
            let next = rx.try_recv().ok().or_else(|| {
                active
                    .iter()
                    .any(|job| !pending_jobs.contains(job))
                    .then(|| deadline.checked_duration_since(Instant::now()))
                    .flatten()
                    .and_then(|remaining| rx.recv_timeout(remaining).ok())
            });
            let Some(next) = next else { break };
            receive(next, &mut active, &mut pending, &mut pending_jobs);
        }
        dispatch(pending);
    }
}

fn run_cohort(worker: &BatchWorker, rx: &mpsc::Receiver<Command>, mut active: BTreeSet<usize>) {
    while !active.is_empty() {
        let mut pending = Vec::with_capacity(active.len());
        let mut pending_jobs = BTreeSet::new();
        while pending.len() < active.len() {
            let Ok(next) = rx.recv() else { return };
            receive(next, &mut active, &mut pending, &mut pending_jobs);
        }
        pending.sort_unstable_by_key(|lane| lane.job);
        worker.dispatch(pending);
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Prefill,
    Sample,
    Consume,
    Raw,
}

impl Operation {
    fn from_request(request: &WorkerRequest) -> Self {
        match request {
            WorkerRequest::Prefill { .. } => Self::Prefill,
            WorkerRequest::SampleToken { .. } => Self::Sample,
            WorkerRequest::ConsumeToken { .. } => Self::Consume,
            WorkerRequest::GenerateRawTokens { .. } => Self::Raw,
            _ => unreachable!("control operations do not enter the frontier scheduler"),
        }
    }

    fn accepts(self, reply: &WorkerResponse) -> bool {
        matches!(
            (self, reply),
            (_, WorkerResponse::Error { .. })
                | (
                    Self::Prefill | Self::Consume,
                    WorkerResponse::Prefilled { .. }
                )
                | (Self::Sample, WorkerResponse::SampledToken { .. })
                | (Self::Consume, WorkerResponse::ConsumedToken { .. })
                | (Self::Raw, WorkerResponse::GeneratedRawTokens { .. })
        )
    }
}

impl BatchWorker {
    fn dispatch(&self, pending: Vec<Submission>) {
        let mut chunk = Vec::new();
        let mut slots = BTreeSet::new();
        let mut capture_bytes = 0usize;
        for lane in pending {
            let lane_bytes = capture_reply_bytes(&lane.lane.request, self.hidden_size);
            if !chunk.is_empty()
                && (chunk.len() == self.limit
                    || slots.contains(&lane.lane.kv_slot)
                    || capture_bytes.saturating_add(lane_bytes) > CAPTURE_REPLY_BUDGET)
            {
                self.dispatch_chunk(std::mem::take(&mut chunk));
                slots.clear();
                capture_bytes = 0;
            }
            slots.insert(lane.lane.kv_slot.clone());
            chunk.push(lane);
            capture_bytes = capture_bytes.saturating_add(lane_bytes);
        }
        if !chunk.is_empty() {
            self.dispatch_chunk(chunk);
        }
    }

    fn dispatch_chunk(&self, chunk: Vec<Submission>) {
        let (requests, pending): (Vec<_>, Vec<_>) = chunk
            .into_iter()
            .map(|Submission { lane, reply, .. }| {
                let operation = Operation::from_request(&lane.request);
                let named_reply = (lane.kv_slot.clone(), operation, reply);
                (lane, named_reply)
            })
            .unzip();
        let mut worker = self.inner.connection();
        let result = worker
            .query(None, &WorkerRequest::FrontierSlotBatch { requests })
            .and_then(|response| {
                self.validate_reply(
                    response,
                    pending.iter().map(|(slot, op, _)| (slot.as_str(), *op)),
                )
                .map_err(RuntimeError::from)
            });
        match result {
            Ok(outcomes) => {
                for ((_, _, reply), outcome) in pending.into_iter().zip(outcomes) {
                    let _ = reply.send(settle(outcome.response));
                }
            }
            Err(RuntimeError::StaleMountEpoch { message }) => {
                // The daemon rejected the entire envelope before admitting any lane.
                for (_, _, reply) in pending {
                    let _ = reply.send(Err(RuntimeError::StaleMountEpoch { message: message.clone() }));
                }
            }
            Err(err) => {
                // An envelope-level fault leaves commitment unknown. In
                // particular, never feed UnknownOp into the raw-thinking retry.
                worker.mark_unhealthy_poisoned(matches!(
                    err,
                    RuntimeError::WorkerFatal(WorkerFatalError::Timeout(_) | WorkerFatalError::HttpTransport(_))
                ));
                let fatal = match err {
                    RuntimeError::WorkerFatal(err @ WorkerFatalError::WorkerPoisoned { .. }) => err,
                    other => WorkerFatalError::WorkerPoisoned {
                        message: format!("frontier batch not acknowledged: {other}"),
                    },
                };
                for (_, _, reply) in pending {
                    let _ = reply.send(Err(fatal.clone().into()));
                }
            }
        }
    }

    fn validate_reply<'a>(
        &self,
        response: WorkerResponse,
        expected: impl ExactSizeIterator<Item = (&'a str, Operation)>,
    ) -> std::result::Result<Vec<FrontierSlotReply>, WorkerFatalError> {
        let WorkerResponse::FrontierSlotBatch {
            outcomes,
            actual_max_batch_size,
            actual_max_batch_size_by_operation: observed,
        } = response
        else {
            return Err(WorkerFatalError::ProtocolMismatch(
                "expected frontier_slot_batch worker response".into(),
            ));
        };
        if outcomes.len() != expected.len()
            || actual_max_batch_size > expected.len()
            || actual_max_batch_size != observed.prefill.max(observed.raw).max(observed.constrained)
        {
            return Err(WorkerFatalError::ProtocolMismatch(
                "invalid frontier outcome count or physical width".into(),
            ));
        }
        for (outcome, (slot, operation)) in outcomes.iter().zip(expected) {
            if let Some(message) = outcome.response.poisoned_reason() {
                return Err(WorkerFatalError::WorkerPoisoned {
                    message: message.to_owned(),
                });
            }
            if outcome.kv_slot != slot || !operation.accepts(&outcome.response) {
                return Err(WorkerFatalError::ProtocolMismatch(format!(
                    "frontier outcome does not acknowledge the requested operation on {slot}"
                )));
            }
        }
        let mut widths = self
            .widths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        widths.prefill = widths.prefill.max(observed.prefill);
        widths.raw = widths.raw.max(observed.raw);
        widths.constrained = widths.constrained.max(observed.constrained);
        Ok(outcomes)
    }
}

fn capture_reply_bytes(request: &WorkerRequest, hidden_size: usize) -> usize {
    let (layers, sites, residual) = match request {
        WorkerRequest::Prefill {
            capture_layers,
            capture_sites,
            capture_residual,
            ..
        }
        | WorkerRequest::ConsumeToken {
            capture_layers,
            capture_sites,
            capture_residual,
            ..
        } => (capture_layers.len(), capture_sites.len(), *capture_residual),
        _ => return 0,
    };
    // Each f32 is sent as a JSON number with a delimiter. Keep aggregate
    // capture replies inside the same framing budget as scalar replies.
    let vectors = layers
        .saturating_add(sites)
        .saturating_mul(1 + usize::from(residual));
    vectors.saturating_mul(hidden_size.saturating_mul(26).saturating_add(128))
}

fn settle(response: WorkerResponse) -> Result<WorkerResponse> {
    match response {
        WorkerResponse::Error {
            message,
            error_kind: Some(WorkerErrorKind::SlotPoisoned),
        } => Err(RuntimeError::SlotPoisoned { message }),
        WorkerResponse::Error {
            message,
            error_kind: Some(WorkerErrorKind::StaleMountEpoch),
        } => Err(RuntimeError::StaleMountEpoch { message }),
        WorkerResponse::Error { message, .. } => {
            Err(WorkerFatalError::RemoteWorkerError { message }.into())
        }
        reply => Ok(reply),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_ready_live_snapshot_requests_dispatch_before_the_deadline() {
        let (tx, rx) = mpsc::channel();
        let (dispatched, observed) = mpsc::channel();
        let (reply, _) = mpsc::channel();
        // Keep the gather deadline out of reach. The only valid dispatch trigger
        // while the command channel remains open is the eight-job ready barrier.
        let submitted = Instant::now() + Duration::from_secs(60);
        for job in 0..8 {
            tx.send(Command::Active(job)).unwrap();
        }
        for job in 0..8 {
            let active = format!("nursery.{job}.default");
            tx.send(Command::Request(Box::new(Submission {
                job,
                submitted,
                lane: FrontierSlotRequest {
                    kv_slot: active.clone(),
                    request: WorkerRequest::GenerateRawTokens {
                        request: portia_core::relay::GenerateRawTokensRequest {
                            slot_id: Some(active),
                            prefix_slot_id: Some(format!("nursery.{job}.pre_turn")),
                            append_token_ids: vec![71],
                            ..Default::default()
                        },
                    },
                },
                reply: reply.clone(),
            })))
            .unwrap();
        }
        let runner = std::thread::spawn(move || {
            run_live(16, LIVE_WINDOW, &rx, |pending| {
                dispatched.send(pending).unwrap();
            });
        });
        let batch = observed.recv_timeout(Duration::from_secs(5));
        drop(tx);
        runner.join().unwrap();
        let batch = batch.unwrap();
        assert_eq!(batch.len(), 8);
        for (job, item) in batch.into_iter().enumerate() {
            assert_eq!(item.job, job);
            assert_eq!(item.lane.kv_slot, format!("nursery.{job}.default"));
            let WorkerRequest::GenerateRawTokens { request } = item.lane.request else {
                panic!("expected raw generation");
            };
            assert_eq!(request.slot_id.as_deref(), Some(item.lane.kv_slot.as_str()));
            assert_eq!(
                request.prefix_slot_id,
                Some(format!("nursery.{job}.pre_turn"))
            );
            assert_eq!(request.append_token_ids, [71]);
        }
    }

    #[test]
    fn parked_and_idle_lanes_never_stall_active_peers_and_parking_wakes_gather() {
        let (tx, rx) = mpsc::channel();
        let (dispatched, observed) = mpsc::channel();
        let (reply, _) = mpsc::channel();
        // Keep the gather deadline 60s away so any stall on idle/parked lanes fails.
        let submitted = Instant::now() + Duration::from_secs(60);
        // 4 lanes enter active spans while jobs 4..12 remain idle in the worker pool.
        for job in 0..4 {
            tx.send(Command::Active(job)).unwrap();
        }
        let runner = std::thread::spawn(move || {
            run_live(16, Duration::from_secs(60), &rx, |pending| {
                dispatched.send(pending.into_iter().map(|s| s.job).collect::<Vec<_>>()).unwrap();
            });
        });

        let submit = |tx: &mpsc::Sender<Command>, job: usize| {
            let active = format!("nursery.{job}.default");
            tx.send(Command::Request(Box::new(Submission {
                job,
                submitted,
                lane: FrontierSlotRequest {
                    kv_slot: active,
                    request: WorkerRequest::ConsumeToken {
                        bank: portia_core::CartridgeBank::Base,
                        pen: portia_core::PenOwner::PayloadPen,
                        token_id: 43,
                        capture_layers: Vec::new(),
                        capture_sites: Vec::new(),
                        capture_residual: false,
                    },
                },
                reply: reply.clone(),
            })))
            .unwrap();
        };

        // Jobs 0, 1, 2 submit token steps while Job 3 enters scalar `clone_kv_slot` / SQLite (`Parked`).
        for job in 0..3 {
            submit(&tx, job);
        }
        assert!(observed.recv_timeout(Duration::from_millis(20)).is_err());
        tx.send(Command::Parked(3)).unwrap();
        assert_eq!(observed.recv_timeout(Duration::from_secs(1)).unwrap(), vec![0, 1, 2]);

        // Subsequent token steps from Jobs 0, 1, 2 flush immediately without waiting for parked Job 3.
        for job in 0..3 {
            submit(&tx, job);
        }
        assert_eq!(observed.recv_timeout(Duration::from_secs(1)).unwrap(), vec![0, 1, 2]);

        drop(tx);
        runner.join().unwrap();
    }

    struct RemoteWorkerEnvGuard(Option<String>);

    impl RemoteWorkerEnvGuard {
        fn set(val: Option<&str>) -> Self {
            let prev = std::env::var("PORTIA_REMOTE_WORKER").ok();
            match val {
                Some(v) => std::env::set_var("PORTIA_REMOTE_WORKER", v),
                None => std::env::remove_var("PORTIA_REMOTE_WORKER"),
            }
            Self(prev)
        }
    }

    impl Drop for RemoteWorkerEnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("PORTIA_REMOTE_WORKER", v),
                None => std::env::remove_var("PORTIA_REMOTE_WORKER"),
            }
        }
    }

    #[test]
    fn live_gather_transport_classifies_stdio_loopback_remote_and_tunneled_http() {
        assert_eq!(
            LiveGatherTransport::Stdio.gather_window(),
            Duration::from_micros(500)
        );
        assert_eq!(
            LiveGatherTransport::LoopbackHttp.gather_window(),
            Duration::from_micros(1_500)
        );
        assert_eq!(
            LiveGatherTransport::RemoteHttp.gather_window(),
            Duration::from_millis(15)
        );

        let _lock = crate::stdio_client::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let _env = RemoteWorkerEnvGuard::set(None);
            assert_eq!(
                LiveGatherTransport::from_http_endpoint_url("http://127.0.0.1:18880/rpc"),
                LiveGatherTransport::LoopbackHttp
            );
            assert_eq!(
                LiveGatherTransport::from_http_endpoint_url("http://localhost:18880/rpc"),
                LiveGatherTransport::LoopbackHttp
            );
            assert_eq!(
                LiveGatherTransport::from_http_endpoint_url("http://10.24.0.9:18880/rpc"),
                LiveGatherTransport::RemoteHttp
            );
        }
        {
            let _env = RemoteWorkerEnvGuard::set(Some("1"));
            let tunneled =
                LiveGatherTransport::from_http_endpoint_url("http://127.0.0.1:18880/rpc");
            assert_eq!(tunneled, LiveGatherTransport::RemoteHttp);
            assert_eq!(tunneled.gather_window(), Duration::from_millis(15));
        }

        // Verify PhysicalQwenWorker::live_gather_transport classifies Stdio via &self.0
        // without acquiring the Stdio Mutex.
        let stdio = Arc::new(Mutex::new(
            crate::StdioQwenWorkerClient::spawn_shell("cat").unwrap(),
        ));
        let physical = PhysicalQwenWorker::from(Arc::clone(&stdio));
        let _held_stdio_lock = stdio.lock().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            tx.send(physical.live_gather_transport()).unwrap();
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            LiveGatherTransport::Stdio
        );
    }

    #[test]
    fn queued_submission_during_inflight_dispatch_gets_fresh_gather_window() {
        let (tx, rx) = mpsc::channel();
        let (dispatched, observed) = mpsc::channel();
        let (reply, _) = mpsc::channel();
        let runner = std::thread::spawn(move || {
            run_live(2, Duration::from_millis(50), &rx, |pending| {
                dispatched
                    .send(pending.into_iter().map(|s| s.job).collect::<Vec<_>>())
                    .unwrap();
            });
        });

        // Simulate Job 1 queueing its step 200ms earlier while Job 0 was in an in-flight forward pass,
        // with both jobs now active when `run_live` begins gathering the next batch.
        tx.send(Command::Active(0)).unwrap();
        tx.send(Command::Active(1)).unwrap();
        tx.send(Command::Request(Box::new(Submission {
            job: 1,
            submitted: Instant::now() - Duration::from_millis(200),
            lane: FrontierSlotRequest {
                kv_slot: "nursery.1.default".into(),
                request: WorkerRequest::ConsumeToken {
                    bank: portia_core::CartridgeBank::Base,
                    pen: portia_core::PenOwner::PayloadPen,
                    token_id: 43,
                    capture_layers: Vec::new(),
                    capture_sites: Vec::new(),
                    capture_residual: false,
                },
            },
            reply: reply.clone(),
        })))
        .unwrap();

        // Must wait for active peer Job 0 instead of expiring immediately on stale `first.submitted`.
        assert!(observed.recv_timeout(Duration::from_millis(10)).is_err());
        tx.send(Command::Request(Box::new(Submission {
            job: 0,
            submitted: Instant::now(),
            lane: FrontierSlotRequest {
                kv_slot: "nursery.0.default".into(),
                request: WorkerRequest::ConsumeToken {
                    bank: portia_core::CartridgeBank::Base,
                    pen: portia_core::PenOwner::PayloadPen,
                    token_id: 43,
                    capture_layers: Vec::new(),
                    capture_sites: Vec::new(),
                    capture_residual: false,
                },
            },
            reply,
        })))
        .unwrap();
        assert_eq!(observed.recv_timeout(Duration::from_secs(1)).unwrap(), vec![1, 0]);

        drop(tx);
        runner.join().unwrap();
    }
}
